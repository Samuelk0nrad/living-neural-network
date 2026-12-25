# Does this decision benefit from another private update?

[Protocol and limits](silent-value-design.md) · [Whole visits](private-timing.md) · [Overview](README.md)

At each test instant the network already sent a command. We changed how many times it updated its memory before the next packet. Each copy then controlled the body with the same weights and its own subsequent feedback. The command and the rewards before another command could arrive matched exactly. The realized branches also reproduced the direct controller's commands, rewards and call counts throughout every window.

Each score is a mean per 40 ms packet. Net subtracts 0.0025 per private update including later calls. The table averages over the first decision's probabilities. Reassigned gives those probabilities to a randomly chosen life of the same age, body, training block and motor delay. Its expected initial cost matches Learned. Hindsight uses the best observed depth separately for raw and net reward. Only the evaluator can see those outcomes.

## Seven main bodies

Mean probabilities for zero, one and two updates were 0.5972, 0.2280, 0.1747 respectively.

| Window | First decision | Raw | Calls per packet | Net |
| --- | ---: | ---: | ---: | ---: |
| 160 ms | Learned | 0.2332598 | 0.5758 | 0.2318203 |
| 160 ms | Reassigned | 0.2332474 | 0.5761 | 0.2318071 |
| 160 ms | None | 0.2331674 | 0.4356 | 0.2320783 |
| 160 ms | One | 0.2333793 | 0.6787 | 0.2316825 |
| 160 ms | Two | 0.2333218 | 0.9238 | 0.2310123 |
| 160 ms | Hindsight | 0.2344485 | — | 0.2330792 |
| 320 ms | Learned | 0.2344237 | 0.5806 | 0.2329721 |
| 320 ms | Reassigned | 0.2343910 | 0.5808 | 0.2329389 |
| 320 ms | None | 0.2344900 | 0.5116 | 0.2332111 |
| 320 ms | One | 0.2344615 | 0.6314 | 0.2328830 |
| 320 ms | Two | 0.2340029 | 0.7524 | 0.2321219 |
| 320 ms | Hindsight | 0.2374225 | — | 0.2359644 |

### Learned minus each comparison

| Window | Comparison | Raw difference | Net difference | Positive net blocks |
| --- | ---: | ---: | ---: | ---: |
| 160 ms | Reassigned | 0.0000124 [0.0000050, 0.0000192] | 0.0000132 [0.0000059, 0.0000200] | 9 |
| 160 ms | None | 0.0000924 [0.0000343, 0.0001593] | -0.0002580 [-0.0003175, -0.0001898] | 1 |
| 160 ms | One | -0.0001195 [-0.0001835, -0.0000559] | 0.0001378 [0.0000657, 0.0002098] | 10 |
| 160 ms | Two | -0.0000620 [-0.0001737, 0.0000378] | 0.0008081 [0.0006886, 0.0009183] | 12 |
| 160 ms | Hindsight | -0.0011887 [-0.0012929, -0.0010965] | -0.0012589 [-0.0013629, -0.0011601] | 0 |
| 320 ms | Reassigned | 0.0000327 [0.0000149, 0.0000492] | 0.0000332 [0.0000154, 0.0000498] | 10 |
| 320 ms | None | -0.0000663 [-0.0002133, 0.0000831] | -0.0002389 [-0.0003786, -0.0000949] | 2 |
| 320 ms | One | -0.0000378 [-0.0001756, 0.0001450] | 0.0000891 [-0.0000580, 0.0002835] | 7 |
| 320 ms | Two | 0.0004208 [0.0000851, 0.0007780] | 0.0008502 [0.0005087, 0.0012154] | 11 |
| 320 ms | Hindsight | -0.0029988 [-0.0032042, -0.0028023] | -0.0029922 [-0.0031963, -0.0027943] | 0 |

| Window | Motor delay | Raw over reassigned | Net over reassigned |
| --- | ---: | ---: | ---: |
| 160 ms | 0 ms | 0.0000117 [0.0000004, 0.0000239] | 0.0000124 [0.0000011, 0.0000246] |
| 160 ms | 40 ms | 0.0000131 [0.0000032, 0.0000215] | 0.0000141 [0.0000041, 0.0000226] |
| 320 ms | 0 ms | 0.0000255 [0.0000042, 0.0000452] | 0.0000259 [0.0000047, 0.0000456] |
| 320 ms | 40 ms | 0.0000399 [0.0000144, 0.0000598] | 0.0000406 [0.0000151, 0.0000604] |

## Four additional bodies

Mean probabilities for zero, one and two updates were 0.6082, 0.2226, 0.1691 respectively.

| Window | First decision | Raw | Calls per packet | Net |
| --- | ---: | ---: | ---: | ---: |
| 160 ms | Learned | 0.0463451 | 0.5584 | 0.0449490 |
| 160 ms | Reassigned | 0.0463417 | 0.5589 | 0.0449445 |
| 160 ms | None | 0.0463356 | 0.4224 | 0.0452797 |
| 160 ms | One | 0.0463646 | 0.6652 | 0.0447016 |
| 160 ms | Two | 0.0463352 | 0.9110 | 0.0440578 |
| 160 ms | Hindsight | 0.0467899 | — | 0.0455117 |
| 320 ms | Learned | 0.0502221 | 0.5611 | 0.0488193 |
| 320 ms | Reassigned | 0.0502205 | 0.5613 | 0.0488172 |
| 320 ms | None | 0.0502777 | 0.4943 | 0.0490419 |
| 320 ms | One | 0.0501868 | 0.6136 | 0.0486528 |
| 320 ms | Two | 0.0500051 | 0.7347 | 0.0481684 |
| 320 ms | Hindsight | 0.0518812 | — | 0.0504432 |

### Learned minus each comparison

| Window | Comparison | Raw difference | Net difference | Positive net blocks |
| --- | ---: | ---: | ---: | ---: |
| 160 ms | Reassigned | 0.0000034 [0.0000009, 0.0000067] | 0.0000045 [0.0000019, 0.0000078] | 11 |
| 160 ms | None | 0.0000094 [-0.0000080, 0.0000292] | -0.0003307 [-0.0003722, -0.0002898] | 0 |
| 160 ms | One | -0.0000195 [-0.0000349, -0.0000046] | 0.0002474 [0.0002141, 0.0002848] | 12 |
| 160 ms | Two | 0.0000098 [-0.0000349, 0.0000531] | 0.0008912 [0.0008430, 0.0009470] | 12 |
| 160 ms | Hindsight | -0.0004449 [-0.0004912, -0.0004023] | -0.0005627 [-0.0005930, -0.0005325] | 0 |
| 320 ms | Reassigned | 0.0000016 [-0.0000081, 0.0000115] | 0.0000021 [-0.0000075, 0.0000119] | 6 |
| 320 ms | None | -0.0000556 [-0.0001248, 0.0000169] | -0.0002226 [-0.0002977, -0.0001443] | 1 |
| 320 ms | One | 0.0000352 [-0.0000298, 0.0001019] | 0.0001666 [0.0000988, 0.0002399] | 11 |
| 320 ms | Two | 0.0002169 [0.0000500, 0.0003981] | 0.0006510 [0.0004848, 0.0008359] | 12 |
| 320 ms | Hindsight | -0.0016592 [-0.0017896, -0.0015226] | -0.0016239 [-0.0017431, -0.0014981] | 0 |

| Window | Motor delay | Raw over reassigned | Net over reassigned |
| --- | ---: | ---: | ---: |
| 160 ms | 0 ms | 0.0000049 [0.0000003, 0.0000108] | 0.0000059 [0.0000010, 0.0000119] |
| 160 ms | 40 ms | 0.0000018 [0.0000002, 0.0000033] | 0.0000030 [0.0000014, 0.0000044] |
| 320 ms | 0 ms | -0.0000008 [-0.0000144, 0.0000124] | -0.0000002 [-0.0000139, 0.0000132] |
| 320 ms | 40 ms | 0.0000040 [-0.0000082, 0.0000159] | 0.0000044 [-0.0000075, 0.0000161] |

Intervals resample the twelve training blocks. The central descriptive comparison is net gain over reassignment on the seven main bodies at 320 ms. A local benefit can coexist with a loss against always skipping. These short windows cannot establish planning or predict the result of changing every decision. The final update in each window pays a charge even if its benefit comes later.

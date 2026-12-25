# Can the wider controller learn more from the same amount of practice?

Recorded on 24 December before any of the new training runs. We had results for six of eight Wider + longer fits (1240, 1241, 1244–1247) on both the [scaling comparison](capacity-design.md) and the [new timing check](cadence-design.md). With a second observation forced, the wider checkpoints struggled despite low motion error. In the timing check the wider models took 1.49 updates per interval on average and earned +0.2271 when allowed to request readings. The smaller models trained for just as long took 1.96 and earned +0.2703. The controls suggested we should look at how training handles a change of width and access to fresh information. This follow-up cannot change earlier results.

## Change only the last stage

Each of the eight independent seeds 1240–1247 supplies one exact goal-trained file with 399,880 parameters. All four wide schedules start with that file after 8,192 physics updates and 24,576 goal updates. The original 12,288-step online run supplies the control. Train three more online continuations for the same number of updates. A fifth controller is the existing 101,640-parameter model trained for the same number of steps. All controllers have the same recurrent operation and outputs.

| Training | Width | Starting online learning rate | Chance a requested reading arrives during training |
| --- | ---: | ---: | ---: |
| Longer | 128 | 0.0007 | 80% |
| Wider + longer | 256 | 0.0007 | 80% |
| Half rate | 256 | 0.00035 | 80% |
| Reliable readings | 256 | 0.0007 | 100% |
| Both | 256 | 0.00035 | 100% |

- Keep AdamW, the full cosine schedule, gradient clipping, random streams, observation and motor interfaces, optional midpoint decision, quoted price, cost, prediction losses, training layouts and evaluation clock unchanged. Changing availability changes the result of a comparison with an already-drawn random number. All networks still decide for themselves whether to request a packet. Reliable readings changes delivery only.
- Each continuation gets 80 generated lives per batch, 64 physical steps per life. Pair world generation and interface randomness across schedules. After different actions the lives can develop differently. Archive the final file from each schedule regardless of reward. Check its recipe, full history, final step and predecessor.
- The half rate is a sensitivity test motivated by [scaling studies](research.md). We do not implement a new parameterization, retune pretraining or claim this is the optimal learning rate. The change also affects the per-step decoupled weight decay. This comparison cannot say whether the smaller model would benefit from the same settings.

## Independent measurements

Use starts 1180000 + 8 × block through 1180007 + 8 × block. Repeat the [four schedules](cadence-design.md) on the seven main and four additional bodies, at both motor delays. Each visit lasts 20 seconds. At evaluation every requested packet arrives. Report requests, trades with both budgets preserved, forced revisions and a fixed first command every 80 ms. Test **physical reward with requested readings**, equally averaging the seven main bodies, both delays and eight starts within each fit. Report additional bodies and all other schedules descriptively.

Use five contrasts on those eight paired scores as a separate family.

1. Half rate minus Wider + longer.
2. Reliable readings minus Wider + longer.
3. Both minus Wider + longer.
4. Both minus Longer.
5. The gain from halving the rate with reliable delivery minus its gain with 80% delivery.

Use the same 20,000 paired bootstrap draws, one-sided sign test and Holm adjustment as the [scaling study](capacity-design.md). Require a positive mean and lower interval endpoint and adjusted p below 0.05. A better result than an earlier training setting can still trail the smaller model. This diagnostic reuses the parent weights that prompted the question. It does not qualify a replacement for the live controller.

[Results](refit.md) · [Code](../../lab/continual/loop/refit.py) · [Reproduction](reproduce.md)

## What changes on a missing packet?

The network still has to request the midpoint itself. In the 80% training condition an unsuccessful delivery can trigger a recurrent update with the previous measurement, previous feedback and zero elapsed time shown to the cell. At 100% delivery those stale updates disappear. The comparison therefore changes what the network observes and when it spends computation on unchanged information. It cannot isolate these two effects. The [timing breakdown](cadence-design.md) is descriptive here as well.
